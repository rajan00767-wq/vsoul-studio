"""Commercial release gate for workflows with pending artifact clearance."""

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
    if not all(p.exists() for p in _REQUIRED_OFFLINE_ARTIFACTS):
        raise HTTPException(status_code=403, detail=RELEASE_BLOCK_REASON)
