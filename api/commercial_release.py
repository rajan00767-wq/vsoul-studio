"""Commercial release gate for workflows with pending artifact clearance."""

import asyncio
import hashlib
import json
import os
import secrets
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path
from fastapi import HTTPException, Request

# Keep polling separate from admission and the default executor used by Redis.
# Only pure checks run here. A cancelled waiter cannot enqueue or dispatch work.
_HEALTH_POOL = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vsoul-health")
_ADMISSION_POOL = ThreadPoolExecutor(max_workers=2, thread_name_prefix="vsoul-admission")


async def run_health_check(check, *args, **kwargs):
    return await asyncio.get_running_loop().run_in_executor(
        _HEALTH_POOL, partial(check, *args, **kwargs)
    )


RELEASE_BLOCK_REASON = (
    "COMMERCIAL_RELEASE_BLOCKED: This workflow is unavailable until its exact "
    "weights, dependencies, and offline runtime are cleared for commercial use."
)

_REQUIRED_OFFLINE_ARTIFACTS = (
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_detection_yunet_2023mar.onnx"),
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_recognition_sface_2021dec.onnx"),
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_landmarker.task"),
)


def _present(path):
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


def _offline_status():
    from scripts.v13_3_24_matte import ARTIFACTS
    evidence = Path(__file__).resolve().parents[1] / "outputs/production_acceptance/v13_3_24"
    package = evidence / "birefnet_package"
    if not all(_present(package / name) for name in ARTIFACTS.values()):
        return "missing_models"
    try:
        items = json.loads((evidence / "birefnet_admission.json").read_bytes())["artifacts"]
        for key, filename in ARTIFACTS.items():
            item = items[key]
            if item["status"] != "approved" or item["path"] != filename:
                return "admission_pending"
            notice = (package / item["notice_path"]).resolve()
            if not notice.is_relative_to(package.resolve()) or not _present(notice):
                return "admission_pending"
    except (OSError, ValueError, TypeError, KeyError, RuntimeError):
        return "admission_pending"
    return "ready"


def _offline_workflow_status():
    status = _offline_status()
    if status != "ready":
        return status
    if os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED") != "1":
        return "release_held"
    # The existing record covers isolated matte extraction only. There is
    # no approved end-to-end offline portrait admission record.
    return "admission_pending"


def require_offline_enhance_release():
    status = _offline_workflow_status()
    if status == "missing_models":
        raise HTTPException(503, "Enhancement is unavailable. Please contact the operator. No new photo is needed.")
    if status != "ready":
        raise HTTPException(403, RELEASE_BLOCK_REASON)


def _qwen_enhance_admitted():
    # The school uniform review cannot authorize process_single_enhance.
    # No reviewed end-to-end Enhance record exists in this candidate.
    return False


def require_qwen_enhance_release():
    if os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED") != "1" or not _qwen_enhance_admitted():
        raise HTTPException(403, RELEASE_BLOCK_REASON)


def workflow_health(redis_ok, cuda_ok, *, live_only=False):
    """Cheap prerequisites only. Never load weights or replace admission checks."""
    from pipelines import qwen_studio_admission as q
    offline = "disabled" if live_only else _offline_workflow_status()
    if live_only:
        qwen = "disabled"
    elif not all(_present(p) for p in _REQUIRED_OFFLINE_ARTIFACTS):
        qwen = "missing_face_models"
    elif not all(_present(q._ROOT / name) for name in q._REQUIRED_WEIGHTS):
        qwen = "missing_models"
    elif os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED") != "1":
        qwen = "release_held"
    elif not cuda_ok:
        qwen = "gpu_unavailable"
    else:
        qwen = "ready"
    uniform = qwen
    if qwen == "ready" and not _qwen_enhance_admitted():
        qwen = "admission_pending"
    if uniform == "ready":
        try:
            q.require_uniform_candidate()
        except RuntimeError:
            uniform = "admission_pending"
    states = {"qwen_enhance": qwen, "offline_enhance": offline, "uniform": uniform}
    if not redis_ok:
        states = {k: "queue_unavailable" if v == "ready" else v for k, v in states.items()}
    return {"workflow_readiness": states,
            "qwen_enhance_enabled": states["qwen_enhance"] == "ready",
            "offline_enhance_enabled": states["offline_enhance"] == "ready"}


def _require_uniform_candidate() -> None:
    from pipelines.qwen_studio_admission import require_uniform_candidate
    try:
        require_uniform_candidate()
    except RuntimeError as exc:
        raise HTTPException(403, RELEASE_BLOCK_REASON) from exc


def _verify_public_uniform() -> None:
    if os.getenv("VSOUL_LOCAL_DESKTOP") == "1" and not os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED"):
        from local_policy import verify_local
        verify_local()
        return
    require_public_prerequisites()
    _require_uniform_candidate()


async def require_model_workflow_release() -> None:
    if os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED") != "1":
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)
    await asyncio.get_running_loop().run_in_executor(_ADMISSION_POOL, _verify_public_uniform)


def require_public_prerequisites() -> None:
    # Presence of locally staged artifacts is evidence, not release approval.
    # Public workflows stay closed unless an operator explicitly enables the
    # release after the separate production acceptance process is complete.
    if (os.getenv("VSOUL_PUBLIC_RELEASE_ENABLED") != "1"
            or not all(p.exists() for p in _REQUIRED_OFFLINE_ARTIFACTS)):
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)


LEGACY_BLOCK_REASON = (
    "LEGACY_WORKFLOW_DISABLED: the SDXL/CodeFormer/analyze endpoints are a "
    "retired product path, kept only for the internal Gradio lab UI, and are "
    "not exposed over HTTP. Set VSOUL_LEGACY_ORCHESTRATOR_ENABLED=1 to re-enable."
)


async def require_legacy_workflow_release() -> None:
    # Deliberately a separate flag from VSOUL_PUBLIC_RELEASE_ENABLED above:
    # that one gates the *live* uniform-swap path pending its own commercial
    # license clearance, and flipping it for that reason must not also reopen
    # these unrelated, unmaintained routes (missing SDXL weights, unbounded
    # client-supplied generate() dimensions -- see production-readiness audit).
    if os.getenv("VSOUL_LEGACY_ORCHESTRATOR_ENABLED") != "1":
        raise HTTPException(status_code=403, detail=LEGACY_BLOCK_REASON)


_MEDIAPIPE_TASK_SHA256 = "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff"


async def require_internal_pilot_release(request: Request) -> None:
    """Loopback-only internal pilot gate requiring explicit operator authorization and verified artifacts."""
    host = request.client.host if request.client else ""
    if host not in ("127.0.0.1", "::1", "localhost"):
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: loopback only")
    if os.getenv("VSOUL_INTERNAL_PILOT_ENABLED") != "1":
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: internal pilot disabled")
    pilot_token = os.getenv("VSOUL_INTERNAL_PILOT_TOKEN")
    supplied_token = request.headers.get("X-VSoul-Pilot-Auth", "")
    if not pilot_token or not secrets.compare_digest(supplied_token.encode(), pilot_token.encode()):
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: missing operator authorization")
    await asyncio.get_running_loop().run_in_executor(_ADMISSION_POOL, _verify_pilot_uniform)
    request.state.internal_pilot_authorized = True


def _verify_pilot_uniform() -> None:
    if os.getenv("VSOUL_INTERNAL_PILOT_ENABLED") != "1":
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)
    if not all(p.exists() for p in _REQUIRED_OFFLINE_ARTIFACTS):
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)
    mp_sha = hashlib.sha256(_REQUIRED_OFFLINE_ARTIFACTS[2].read_bytes()).hexdigest()
    if mp_sha != _MEDIAPIPE_TASK_SHA256:
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: face_landmarker.task checksum mismatch")
    _require_uniform_candidate()


async def require_queued_model_workflow_release(job_type: str, metadata: dict) -> None:
    if os.getenv("VSOUL_LOCAL_DESKTOP") == "1":
        if job_type != "uniform_swap" or metadata.get("engine") != "qwen-image-edit" or metadata.get("client_direct") is not True:
            raise HTTPException(403, "Local uniform testing only")
        await asyncio.to_thread(_verify_public_uniform)
        return
    if job_type == "qwen_enhance":
        require_qwen_enhance_release()
        await asyncio.to_thread(require_public_prerequisites)
        return
    if (job_type == "uniform_swap"
            and metadata.get("internal_pilot_authorized") is True
            and os.getenv("VSOUL_INTERNAL_PILOT_ENABLED") == "1"):
        await asyncio.get_running_loop().run_in_executor(_ADMISSION_POOL, _require_uniform_candidate)
        return
    await require_model_workflow_release()
