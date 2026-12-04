"""Single-use internal Qwen qualifications issued by a local operator."""

from dataclasses import dataclass
import hashlib
import json
import platform
import sys
from pathlib import Path
import time
from uuid import UUID

from pipelines import qwen_studio_admission
from pipelines.uniform_encoder_inputs import QUALIFICATION_ENCODER_LIMITS
from scripts.commercial_model_admission import Artifact, admit, checked_file

_ROOT = Path(__file__).resolve().parents[1]
_PRIVATE = _ROOT / "scratch" / "uniform_qualification"
_EVIDENCE_KEYS = {"offline_cold_start", "missing_artifact", "native_runtime_inventory"}
_EIGHT_STEP_ADAPTER = "models/loras/Qwen-Image-Edit-2511-Lightning-8steps-V1.0-bf16.safetensors"
_APP_FILES = {
    "main.py", "job_store.py", "index.html", "api/routes.py",
    "api/private_operator.py", "api/private_review.py", "api/school_id_review.py",
    "api/commercial_release.py", "scripts/issue_private_operator_grant.py",
    "pipelines/qwen_edit_pipeline.py", "pipelines/qwen_studio_background.py",
    "pipelines/qwen_uniform_qualification.py", "pipelines/uniform_encoder_inputs.py",
    # Decides the final crop geometry of every delivered photograph, so a
    # change to it must invalidate the admitted bundle like any other
    # application file. It was missing while adaptive wide-hair framing
    # changed that geometry.
    "pipelines/school_id_framing.py",
    # Same rule, same omission. Both are reached on the live uniform route
    # (main.py -> uniform_swap.orchestrator) and both decide what the delivered
    # photograph looks like: quality_validator decides whether a portrait
    # passes quality validation at all, and image_normalizer computes the
    # passport framing geometry that school_id_framing then crops to. Both were
    # modified -- the texture gate's fail-open paths and the crown sanity clamp
    # -- while outside this set, so the bundle stayed "verified" across a change
    # to whether a portrait is deliverable.
    "pipelines/uniform_swap/quality_validator.py",
    "pipelines/uniform_swap/image_normalizer.py",
}


@dataclass(frozen=True)
class Qualification:
    source: Path
    reference: Path
    directory: Path
    collar_type: str = "MANDARIN"
    seed: int | None = None
    fit_diffusion_source: bool = False
    steps: int = 4
    adaptive_lighting: bool = False
    lighting_evidence: str | None = None

    def generation_options(self):
        return {
            "studio_encoder_limits": QUALIFICATION_ENCODER_LIMITS,
            "studio_artifact_directory": self.directory,
            "generation_profile": self.directory / "stages.jsonl",
            "seed": self.seed,
            "studio_fit_diffusion_source": self.fit_diffusion_source,
        }


def _read_permit(job_id: str) -> Qualification:
    if str(UUID(job_id)) != job_id:
        raise ValueError("Noncanonical qualification ID")
    directory = _PRIVATE / job_id
    if directory.resolve() != directory or not directory.is_dir():
        raise ValueError("A local qualification directory is required")
    grant = json.loads((directory / "authorization.json").read_bytes())
    if (grant.get("purpose") != "single_internal_uniform_qualification"
            or grant.get("operator_authorized") is not True
            or grant.get("job_id") != job_id
            or not time.time() < grant.get("expires_at", 0)):
        raise ValueError("No valid run-specific operator authorization")
    collar_type = grant.get("collar_type")
    if collar_type not in ("POINTED", "MANDARIN"):
        raise ValueError("A supported reference collar must be authorized")
    seed = grant.get("seed")
    if seed is not None and (type(seed) is not int or not 0 <= seed < 2**63):
        raise ValueError("The qualification seed must be a nonnegative 63-bit integer")
    fit_diffusion_source = grant.get("fit_diffusion_source", False)
    if type(fit_diffusion_source) is not bool:
        raise ValueError("Diffusion source fitting must be authorized as a boolean")
    steps = grant.get("steps", 4)
    if type(steps) is not int or steps not in (4, 8):
        raise ValueError("Qualification requires a four- or eight-step Lightning schedule")
    adaptive_lighting = grant.get("adaptive_lighting", False)
    lighting_evidence = grant.get("lighting_evidence")
    if (type(adaptive_lighting) is not bool
            or (adaptive_lighting and (steps != 4 or not fit_diffusion_source))
            or lighting_evidence not in (None, "mild", "moderate", "significant", "lost_detail")
            or (lighting_evidence is not None and not adaptive_lighting)):
        raise ValueError("Invalid private lighting qualification settings")
    runtime_file = checked_file(
        _ROOT, "scratch/uniform_qualification/runtime_admission.json", grant["runtime_sha256"],
    )
    runtime = json.loads(runtime_file.read_bytes())
    if runtime.get("decision") != "admitted_internal_local_execution" or runtime.get("blocks") != []:
        raise ValueError("Qualification runtime has not been admitted")
    if set(runtime["evidence"]) != _EVIDENCE_KEYS:
        raise ValueError("Offline and native runtime evidence is incomplete")
    if runtime.get("host") != platform.node():
        raise ValueError("The current host differs from the admitted runtime host")
    with Path(sys.executable).open("rb") as executable:
        if hashlib.file_digest(executable, "sha256").hexdigest() != runtime.get("python_sha256"):
            raise ValueError("The current interpreter differs from the admitted runtime")
    application = runtime["application_sha256"]
    required_application = _APP_FILES
    if adaptive_lighting:
        required_application = required_application | {
            "pipelines/adaptive_lighting.py", "pipelines/v13_3_44_finishing.py",
            "scripts/school_id_shadow.py", "scripts/v13_3_23_face.py",
            "config/v13_3_23_face_admission.json",
        }
    if not required_application <= application.keys():
        raise ValueError("The browser and worker application bundle is incomplete")
    for name, digest in application.items():
        checked_file(_ROOT, name, digest)

    for receipt in runtime["evidence"].values():
        checked_file(_ROOT, receipt["path"], receipt["sha256"])

    prior = json.loads(qwen_studio_admission._REVIEW.read_bytes())["artifacts"]
    model_files = runtime["artifacts"]
    for name, weight in prior.items():
        if name not in model_files or model_files[name]["sha256"] != weight["sha256"]:
            raise ValueError(f"Qualification manifest does not bind reviewed weight {name}")
    model_root = _ROOT / "models" / "qwen_image_edit"
    required = {"config/qwen_image_edit_2511_transformer.json", *prior}
    if steps == 8:
        required.add(_EIGHT_STEP_ADAPTER)
    required.update(
        f"outputs/production_acceptance/v13_3_23/provisioned/{name}" for name in (
            "face_detection_yunet_2023mar.onnx", "face_recognition_sface_2021dec.onnx", "face_landmarker.task",
        )
    )
    required.update(
        f"outputs/production_acceptance/v13_3_24/birefnet_package/{name}" for name in (
            "birefnet.py", "BiRefNet_config.py", "config.json", "model.safetensors",
        )
    )
    for component in ("processor", "tokenizer", "scheduler", "text_encoder", "vae"):
        files = [path for path in (model_root / component).rglob("*") if path.is_file()]
        if not files:
            raise ValueError(f"Required local Qwen component is unavailable: {component}")
        required.update(path.relative_to(_ROOT).as_posix() for path in files)
    if not required <= model_files.keys():
        raise ValueError("Qualification manifest does not cover all local Qwen inputs")
    if any(name != entry.get("path") for name, entry in model_files.items()):
        raise ValueError("Qualification artifact IDs must match loader paths")
    reviewed = {name: Artifact(**entry) for name, entry in model_files.items()}
    admit(_ROOT, tuple(reviewed), reviewed)

    return Qualification(
        checked_file(directory, "source.png", grant["source_sha256"]),
        checked_file(directory, "reference.png", grant["reference_sha256"]),
        directory,
        collar_type,
        seed,
        fit_diffusion_source,
        steps,
        adaptive_lighting,
        lighting_evidence,
    )


def inspect_qualification(job_id: str) -> Qualification:
    try:
        return _read_permit(job_id)
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as error:
        raise RuntimeError(f"QUALIFICATION_BLOCKED: {error}") from error


def claim_qualification(job_id: str) -> Qualification:
    permit = inspect_qualification(job_id)
    try:
        with (permit.directory / "consumed").open("x", encoding="utf-8") as receipt:
            receipt.write(job_id)
    except FileExistsError as error:
        raise RuntimeError("QUALIFICATION_BLOCKED: authorization was already consumed") from error
    return permit


def run_qualification(job_id, progress_callback=None):
    from pipelines.qwen_studio_background import run_studio_uniform

    started = time.perf_counter()
    path = run_studio_uniform(
        None, None, job_id=job_id, background="4,126,246",
        collar_type=None, size=(600, 800),
        progress_callback=progress_callback, qualification_id=job_id,
    )
    (path.parent / "qualification_summary.json").write_text(
        json.dumps({"elapsed_seconds": time.perf_counter() - started, "preview": path.name,
                    "customer_delivery": False}, indent=2), encoding="utf-8",
    )
