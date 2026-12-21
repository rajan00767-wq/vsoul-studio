"""Establish one accepted portrait before the existing private Studio uniform flow."""

from dataclasses import dataclass
from hashlib import sha256
from time import perf_counter

import numpy as np
from PIL import Image

from pipelines.studio_neck_compositing import StudioNeckPreflightReview


@dataclass(frozen=True)
class AcceptedStudioPortrait:
    image: Image.Image
    evidence: dict


@dataclass(frozen=True)
class ReviewedPoseArtifact:
    image: Image.Image
    source_rgb_sha256: str
    corrected_rgb_sha256: str
    authorization: str


class StudioPortraitPreparer:
    """Use independently qualified intake, pose, gaze and identity assessors.

    A pose-only candidate must come from a separate authorized workflow.
    This stage does not initiate Qwen inference.
    """

    def __init__(self, quality, pose, identity, *, enhance=None, pose_artifact=None):
        self.quality = quality
        self.pose = pose
        self.identity = identity
        self.enhance = enhance
        self.pose_artifact = pose_artifact

    def __call__(self, original):
        original = original.convert("RGB")
        timings = {}

        def check(stage, operation, *args):
            started = perf_counter()
            value = operation(*args)
            timings[stage] = round(perf_counter() - started, 5)
            return value

        if check("input_quality", self.quality, original) is not True:
            raise StudioNeckPreflightReview("studio_input_quality_unverified")
        pose = check("input_pose_gaze", self.pose, original)
        route = pose.get("route")
        gaze = pose.get("gaze")
        if gaze != "CAMERA_FACING":
            raise StudioNeckPreflightReview("studio_gaze_review_required")

        image = original
        if route == "rotate_expanded":
            from scripts.v13_3_23_geometry import correct_roll

            corrected = check("deterministic_roll", lambda rgb: correct_roll(
                rgb, pose["eye_roll"], shoulder_degrees=pose["shoulder_tilt"],
            ), np.asarray(original))
            image = Image.fromarray(corrected)
        elif route == "pose_only_candidate" and self.pose_artifact is not None:
            artifact = check("load_authorized_pose_result", self.pose_artifact, original)
            if (not isinstance(artifact, ReviewedPoseArtifact) or not artifact.authorization.strip()
                    or artifact.source_rgb_sha256 != sha256(original.tobytes()).hexdigest()
                    or artifact.image.mode != "RGB"
                    or artifact.corrected_rgb_sha256 != sha256(artifact.image.tobytes()).hexdigest()):
                raise StudioNeckPreflightReview("studio_pose_artifact_unverified")
            image = artifact.image
        elif route != "skip":
            raise StudioNeckPreflightReview("studio_pose_review_required")

        if route != "skip":
            post = check("corrected_pose_gaze", self.pose, image)
            if post.get("route") != "skip" or post.get("gaze") != "CAMERA_FACING":
                raise StudioNeckPreflightReview("studio_corrected_pose_or_gaze_unverified")
            if check("corrected_identity", self.identity, original, image) is not True:
                raise StudioNeckPreflightReview("studio_corrected_identity_unverified")

        lighting = {"decision": "PRESERVE", "applied": False}
        if self.enhance is not None:
            result = check("natural_enhancement", self.enhance, image)
            if result.review_required or result.decision not in {"PRESERVE", "BOUNDED_EXPOSURE", "LOCALIZED_LIGHTING"}:
                raise StudioNeckPreflightReview("studio_lighting_review_required")
            if result.applied:
                enhanced = Image.fromarray(result.rgb).convert("RGB")
                if enhanced.size != image.size or check("enhanced_identity", self.identity, original, enhanced) is not True:
                    raise StudioNeckPreflightReview("studio_enhanced_identity_unverified")
                image = enhanced
            lighting = {"decision": result.decision, "applied": result.applied}

        return AcceptedStudioPortrait(image, {
            "original_rgb_sha256": sha256(original.tobytes()).hexdigest(),
            "accepted_rgb_sha256": sha256(image.tobytes()).hexdigest(),
            "pose_route": route, "gaze": gaze, "lighting": lighting, "seconds": timings,
        })
