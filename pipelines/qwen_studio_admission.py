"""Release decision for the exact local Qwen school uniform runtime."""

import json
from pathlib import Path

from scripts.commercial_model_admission import checked_file

_ROOT = Path(__file__).resolve().parents[1]
_REVIEW = _ROOT / "outputs/production_acceptance/v13_3_41/qwen_artifact_admission.json"


def require_studio_uniform_admission() -> None:
    """Require explicit clearance for this runtime and verify recorded weights."""
    try:
        review = json.loads(_REVIEW.read_bytes())
        if review.get("status") != "approved" or review.get("blocks") or not review.get("artifacts"):
            raise ValueError("Qwen school uniform runtime review is held or incomplete")
        for name, artifact in review["artifacts"].items():
            if artifact.get("matched_previously_reviewed") is not True:
                raise ValueError(f"Unreviewed artifact: {name}")
            checked_file(_ROOT, name, artifact["sha256"])
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise RuntimeError(f"COMMERCIAL_RELEASE_BLOCKED: {exc}") from exc
