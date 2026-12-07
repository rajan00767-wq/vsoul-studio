"""Commercial release gate for workflows with pending artifact clearance."""

import hashlib
import os
from pathlib import Path
from fastapi import HTTPException, Request


RELEASE_BLOCK_REASON = (
    "COMMERCIAL_RELEASE_BLOCKED: This workflow is unavailable until its exact "
    "weights, dependencies, and offline runtime are cleared for commercial use."
)

_REQUIRED_OFFLINE_ARTIFACTS = (
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_detection_yunet_2023mar.onnx"),
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_recognition_sface_2021dec.onnx"),
    Path("outputs/production_acceptance/v13_3_23/provisioned/face_landmarker.task"),
)


async def require_model_workflow_release() -> None:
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
    if request.headers.get("X-VSoul-Pilot-Auth") != "internal-pilot-authorized":
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: missing operator authorization")
    if not all(p.exists() for p in _REQUIRED_OFFLINE_ARTIFACTS):
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)
    mp_sha = hashlib.sha256(_REQUIRED_OFFLINE_ARTIFACTS[2].read_bytes()).hexdigest()
    if mp_sha != _MEDIAPIPE_TASK_SHA256:
        raise HTTPException(status_code=403, detail="PILOT_ACCESS_DENIED: face_landmarker.task checksum mismatch")
