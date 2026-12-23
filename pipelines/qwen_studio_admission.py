"""Release decision for the exact local Qwen school uniform runtime."""

import hashlib
import importlib.util
import json
import os
import re
from importlib import metadata
from io import BytesIO
from zipfile import BadZipFile, ZipFile
from pathlib import Path

from scripts.commercial_model_admission import checked_file

_ROOT = Path(__file__).resolve().parents[1]
_REVIEW = _ROOT / "outputs/production_acceptance/v13_3_41/qwen_artifact_admission.json"
# Bind the dispatch, review and delivery decisions as well as the generator.
_REQUIRED_APPLICATION = frozenset({
    "api/delivery_routes.py", "api/batch_delivery.py", "index.html",
    "main.py", "job_store.py", "api/commercial_release.py", "api/routes.py",
    "api/client_uniform.py", "api/school_id_review.py", "api/session_ownership.py",
    "api/uniform_submission.py", "pipelines/qwen_studio_admission.py",
    "pipelines/phase2_planner.py", "pipelines/studio_light_review.py",
    "pipelines/qwen_edit_pipeline.py", "pipelines/qwen_studio_background.py",
    "pipelines/adaptive_lighting.py", "pipelines/school_id_framing.py",
    "scripts/qwen_inference_core.py", "scripts/v13_3_23_face.py", "scripts/commercial_model_admission.py",
})
DELIGHT_50 = "models/loras/Studio-DeLight-50-Lightning4-BF16.safetensors"
DELIGHT_50_SHA256 = "a1916e5fe6f15f872cee63ae85d920a0b8d298af3a1ee94750a6b2fcfce344a0"


def verified_enhance_adapter(steps):
    """Local single-image Enhance only. This adapter already includes Lightning."""
    from api.client_uniform import enabled
    if steps != 4 or not enabled():
        raise ValueError("Expected a four-step local Enhance job")
    return checked_file(_ROOT, "models/loras/Studio-DeLight-75-Lightning4-BF16.safetensors", "76848dfee3bb2b6595f4d7e18e009dc46f4278bbfa421a8dafa8db840c1214d0")


def verified_delight_adapter(steps):
    """This four-step adapter already contains Lightning. Never fall back to plain weights."""
    if steps != 4:
        raise ValueError("Studio DeLight 50% requires four steps")
    return checked_file(_ROOT, DELIGHT_50, DELIGHT_50_SHA256)


_REQUIRED_WEIGHTS = {
    DELIGHT_50,
    "models/qwen_image_edit/qwen-image-edit-2511-Q4_K_M.gguf",
    "models/qwen_image_edit/vae/diffusion_pytorch_model.safetensors",
    "models/loras/Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
    *(f"models/qwen_image_edit/text_encoder/model-{part:05d}-of-00004.safetensors" for part in range(1, 5)),
}


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _archive(data):
    with ZipFile(BytesIO(data)) as bundle:
        names = bundle.namelist()
        if not names or len(set(names)) != len(names):
            raise ValueError("Invalid release archive")
        return {name: bundle.read(name) for name in names}


def _verify_candidate(review, raw):
    # Deployment controls the pin independently of the editable review and ZIP.
    # Authenticate before parsing nested archives. Never derive trust from a job.
    if _sha(raw) != os.environ.get("VSOUL_UNIFORM_REVIEW_SHA256"):
        raise ValueError("Untrusted uniform decision")
    path = Path(os.environ["VSOUL_UNIFORM_CANDIDATE_ZIP"])
    if not path.is_absolute():
        raise ValueError("Absolute candidate path required")
    kit = path.read_bytes()
    if _sha(kit) != review["candidate_sha256"]:
        raise ValueError("Uniform candidate mismatch")
    outer = _archive(kit)
    release = json.loads(outer["release.json"])
    if (release["release_authorized"] is not True or release["status"] != "APPROVED"
            or _sha(outer["review.zip"]) != review["review_sha256"]
            or release["review_sha256"] != review["review_sha256"]):
        raise ValueError("Candidate held or package mismatch")
    payload = _archive(outer["review.zip"])
    app = _archive(payload["application.zip"])
    if len(app) != release["application_files"] or not _REQUIRED_APPLICATION <= app.keys():
        raise ValueError("Incomplete application")
    for name, data in app.items():
        checked_file(_ROOT, name, _sha(data))
    checked_file(_ROOT.parent, "external.lock", _sha(payload["external.lock"]))
    lock = payload["external.lock"].decode().splitlines()
    if not lock or len(lock) != release["external_wheels"]:
        raise ValueError("Incomplete dependency lock")
    for line in lock:
        name, version = line.split(" --hash=sha256:")[0].split("==")
        if metadata.version(name) != version:
            raise ValueError("Installed dependency mismatch")
    wheel, = [name for name in payload if name.startswith("diffusers-") and name.endswith(".whl")]
    if _sha(payload[wheel]) != release["wheel_sha256"]:
        raise ValueError("Diffusers wheel mismatch")
    spec = importlib.util.find_spec("diffusers")
    if spec is None or not spec.origin or metadata.version("diffusers") != release["diffusers"]:
        raise ValueError("Diffusers installation mismatch")
    site = Path(spec.origin).resolve().parents[1]
    members = _archive(payload[wheel])
    if "diffusers/__init__.py" not in members:
        raise ValueError("Incomplete Diffusers wheel")
    for name, data in members.items():
        if not name.endswith(".dist-info/RECORD"):
            checked_file(site, name, _sha(data))


def require_uniform_candidate() -> dict:
    """Check the deployment and approval before queue writes and worker dispatch."""
    try:
        raw = _REVIEW.read_bytes()
        review = json.loads(raw)
        if (not isinstance(review, dict) or review.get("status") != "approved"
                or review.get("blocks") != [] or not review.get("artifacts")):
            raise ValueError("Qwen school uniform runtime review is held or incomplete")
        artifacts = review["artifacts"]
        if not isinstance(artifacts, dict) or not _REQUIRED_WEIGHTS <= artifacts.keys():
            raise ValueError("Qwen Studio weight review is incomplete")
        if review.get("release_authorized") is not True:
            raise ValueError("Uniform release not authorized")
        for name, artifact in artifacts.items():
            if (not isinstance(artifact, dict) or artifact.get("matched_previously_reviewed") is not True
                    or not re.fullmatch(r"[0-9a-f]{64}", artifact.get("sha256", ""))):
                raise ValueError(f"Unreviewed artifact: {name}")
        if DELIGHT_50 in _REQUIRED_WEIGHTS and artifacts[DELIGHT_50]["sha256"] != DELIGHT_50_SHA256:
            raise ValueError("Unexpected combined Studio adapter")
        _verify_candidate(review, raw)
        return artifacts
    except (OSError, ValueError, KeyError, TypeError, RuntimeError, BadZipFile, ImportError, IndexError) as exc:
        raise RuntimeError(f"COMMERCIAL_RELEASE_BLOCKED: {exc}") from exc


def require_studio_uniform_admission(*, parallel=False) -> dict:
    """Recheck the candidate and hash all reviewed weights just before use."""
    if os.getenv("VSOUL_LOCAL_DESKTOP") == "1":
        from local_policy import verify_local
        artifacts = verify_local()
    else:
        artifacts = require_uniform_candidate()
    try:
        if parallel and os.getenv("VSOUL_LOCAL_DESKTOP") == "1":
            # Independent sequential reads, bounded even on high-core hosts.
            # Rehash every file for every job. No trust decisions are cached.
            from concurrent.futures import ThreadPoolExecutor
            def verify(name):
                checked_file(_ROOT, name, artifacts[name]["sha256"])
            with ThreadPoolExecutor(max_workers=3) as pool:
                list(pool.map(verify, artifacts))
        else:
            for name, artifact in artifacts.items():
                checked_file(_ROOT, name, artifact["sha256"])
        return artifacts
    except (OSError, ValueError, RuntimeError) as exc:
        raise RuntimeError(f"COMMERCIAL_RELEASE_BLOCKED: {exc}") from exc
