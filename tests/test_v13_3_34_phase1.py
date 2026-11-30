import hashlib
import json

import pytest

from api.school_id_phase1 import GARMENT_CHECKS, PROTECTED_CHECKS, SOURCE_CHECKS, reviewed_source_file, route_decision


def test_source_gate_binds_review_to_exact_bytes(tmp_path):
    source = tmp_path / "student.png"
    source.write_bytes(b"reviewed")
    checks = {key: "pass" for key in SOURCE_CHECKS}
    entry = {"source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(), "source_review": checks}
    manifest = tmp_path / "intake.json"
    manifest.write_text(json.dumps({"cases": {"student": entry}}))
    reviewed_source_file(source, manifest)
    checks["gaze"] = "review"
    manifest.write_text(json.dumps({"cases": {"student": entry}}))
    with pytest.raises(ValueError, match="SOURCE_REVIEW_REQUIRED: gaze"):
        reviewed_source_file(source, manifest)
    checks["gaze"] = "fail"
    manifest.write_text(json.dumps({"cases": {"student": entry}}))
    with pytest.raises(ValueError, match="SOURCE_REJECTED: gaze"):
        reviewed_source_file(source, manifest)
    source.write_bytes(b"different")
    with pytest.raises(ValueError, match="no reviewed intake"):
        reviewed_source_file(source, manifest)


def test_refinement_requires_intact_anatomy_and_only_minor_garment_defects():
    findings = {key: "pass" for key in (*PROTECTED_CHECKS, *GARMENT_CHECKS)}
    findings["placket"] = "minor"

    def decide(**options):
        return route_decision("fashn_qwen_refinement", source="ELIGIBLE",
                              observed_face=options.pop("observed_face", True), findings=findings, **options)

    assert decide() == "UNIFORM_REFINEMENT_REQUIRED"
    assert decide(refinement_attempted=True) == "FINAL_REVIEW_REQUIRED"
    assert decide(observed_face=False) == "FACE_GENERATION_FAILED"
    assert decide() != "APPROVED"
    findings["shoulders"] = "fail"
    assert decide() == "SHOULDER_BOUNDARY_FAILED"
    findings.update(shoulders="pass", neck="fail")
    assert decide() == "COLLAR_BOUNDARY_FAILED"
    findings.update(neck="pass", hair_accessories="fail")
    assert decide() == "ACCESSORY_REVIEW_REQUIRED"
