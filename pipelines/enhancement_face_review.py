"""Hash-verified local face checks for the Qwen Enhance development path."""

import json
from pathlib import Path

import cv2
import numpy as np

from scripts.commercial_model_admission import Artifact
from scripts.v13_3_23_face import Face, FaceProvider


def load_enhancement_face_provider() -> FaceProvider:
    root = Path(__file__).resolve().parents[1]
    manifest = json.loads((root / "config/v13_3_23_face_admission.json").read_bytes())
    models = root / "outputs/production_acceptance/v13_3_23/provisioned"
    artifacts = {name: Artifact(**entry) for name, entry in manifest["artifacts"].items()}
    return FaceProvider(models, artifacts)


def require_matching_face(provider: FaceProvider, source_face: Face, candidate_bgr: np.ndarray) -> float:
    if source_face.count != 1 or source_face.status != "observed":
        raise RuntimeError(f"Enhance requires one qualified source face ({source_face.status}).")

    candidate_face = provider.inspect(candidate_bgr)
    if candidate_face.count != 1 or candidate_face.status != "observed":
        raise RuntimeError(f"Enhance requires one qualified generated face ({candidate_face.status}).")

    score = provider.similarity(source_face, candidate_face)
    if score is None or not np.isfinite(score):
        raise RuntimeError("Enhance identity verification could not measure SFace similarity.")
    if score < 0.75:
        raise RuntimeError(f"Enhance identity verification failed the SFace similarity check ({score:.3f}; minimum 0.750).")

    source_points = source_face.landmarks
    candidate_points = candidate_face.landmarks
    transform, _ = cv2.estimateAffinePartial2D(candidate_points, source_points, method=cv2.LMEDS)
    if transform is None:
        raise RuntimeError("Enhance identity verification could not align the facial landmarks.")
    aligned = cv2.transform(candidate_points[None, :, :], transform)[0]
    eye_distance = np.linalg.norm(source_points[1] - source_points[0])
    geometry_rmse = float(np.sqrt(np.mean(((source_points - aligned) / eye_distance) ** 2)))
    if not np.isfinite(geometry_rmse) or geometry_rmse > 0.035:
        raise RuntimeError("Enhance identity verification did not pass the facial geometry check.")
    return score
