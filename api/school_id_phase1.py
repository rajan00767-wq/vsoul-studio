"""Conservative Phase 1 decisions for explicitly selected development routes."""

import hashlib
import json
from pathlib import Path

SOURCE_CHECKS = ("clarity", "pose", "gaze", "lighting", "neck_shoulders", "garment_context", "complete_hair")
PROTECTED_CHECKS = ("identity", "neck", "shoulders", "hair_accessories")
GARMENT_CHECKS = ("collar", "placket", "fitting", "pattern", "badge_tie", "source_clothing")
DEFAULT_NECK_ACCESSORY_POLICY = "REMOVE"
PRESERVED_ACCESSORIES = ("hair", "facial", "ear")


def accessory_decision(findings, neck_policy=DEFAULT_NECK_ACCESSORY_POLICY):
    expected_neck = {"REMOVE": {"removed", "absent"}, "PRESERVE": {"retained", "absent"}}
    if neck_policy not in expected_neck:
        raise ValueError("Unknown neck accessory policy")
    if (any(findings.get(name) != "pass" for name in PRESERVED_ACCESSORIES)
            or findings.get("neck") not in expected_neck[neck_policy]
            or findings.get("school_uniform") != "pass"):
        return "ACCESSORY_REVIEW_REQUIRED"
    return "ACCESSORY_CHECK_PASSED"


def badge_free_review(findings):
    """Use explicit full-image findings. Matte or face measures cannot certify logos."""
    if findings.get("visible_garment_markings") == "present":
        return "GARMENT_FIT_FAILED"
    if findings.get("badge_area_texture") == "distorted":
        return "GARMENT_FIT_FAILED"
    if (findings.get("visible_garment_markings") != "absent"
            or findings.get("badge_area_texture") not in {"continuous", "outside_source_frame"}):
        return "FINAL_REVIEW_REQUIRED"
    return "BADGE_FREE_CHECK_PASSED"


def source_decision(face_reason, reviewed_checks):
    if face_reason or any(reviewed_checks.get(name) == "fail" for name in SOURCE_CHECKS):
        return "SOURCE_REJECTED"
    if any(reviewed_checks.get(name) != "pass" for name in SOURCE_CHECKS):
        return "SOURCE_REVIEW_REQUIRED"
    return "ELIGIBLE"


def reviewed_source_file(person, manifest_path):
    """Bind operator intake findings to the exact uploaded source bytes."""
    digest = hashlib.sha256(Path(person).read_bytes()).hexdigest()
    manifest = json.loads(Path(manifest_path).read_bytes())
    entry = next((row for row in manifest["cases"].values() if row["source_sha256"] == digest), None)
    if entry is None:
        raise ValueError("SOURCE_REVIEW_REQUIRED: no reviewed intake for this photograph")
    checks = entry["source_review"]
    reason = entry.get("source_face_reason")
    decision = source_decision(reason, checks)
    if decision != "ELIGIBLE":
        missing = [key for key in SOURCE_CHECKS if checks.get(key) != "pass"]
        raise ValueError(f"{decision}: {', '.join(([reason] if reason else []) + missing)}")


def route_decision(route, *, source, observed_face=False, findings=None, refinement_attempted=False,
                   accessories=None, neck_policy=DEFAULT_NECK_ACCESSORY_POLICY):
    if route not in {"qwen_direct", "fashn_direct", "fashn_qwen_refinement"}:
        raise ValueError("Select a supported development route")
    if source != "ELIGIBLE":
        return source
    if findings is None:
        return "GENERATION_PENDING"
    if not observed_face:
        return "FACE_GENERATION_FAILED"
    for key, failed, uncertain in (
        ("identity", "IDENTITY_REVIEW_REQUIRED", "IDENTITY_REVIEW_REQUIRED"),
        ("neck", "COLLAR_BOUNDARY_FAILED", "FINAL_REVIEW_REQUIRED"),
        ("shoulders", "SHOULDER_BOUNDARY_FAILED", "FINAL_REVIEW_REQUIRED"),
    ):
        status = findings.get(key)
        if status != "pass":
            return failed if status == "fail" else uncertain
    if accessories is None:
        if findings.get("hair_accessories") != "pass":
            return "ACCESSORY_REVIEW_REQUIRED"
    elif accessory_decision(accessories, neck_policy) != "ACCESSORY_CHECK_PASSED":
        return "ACCESSORY_REVIEW_REQUIRED"
    if any(findings.get(key) == "fail" for key in GARMENT_CHECKS):
        return "GARMENT_FIT_FAILED"
    if (route == "fashn_qwen_refinement" and not refinement_attempted
            and all(findings.get(key) in {"pass", "minor"} for key in GARMENT_CHECKS)
            and any(findings.get(key) == "minor" for key in GARMENT_CHECKS)):
        return "UNIFORM_REFINEMENT_REQUIRED"
    return "FINAL_REVIEW_REQUIRED"
