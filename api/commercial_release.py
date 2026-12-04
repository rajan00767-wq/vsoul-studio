"""Commercial release gate for workflows with pending artifact clearance."""

import os
from pathlib import Path
from fastapi import HTTPException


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
