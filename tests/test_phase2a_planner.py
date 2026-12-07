import pathlib
import numpy as np
from PIL import Image

from pipelines import phase2_planner as p2


def test_phase2a_planner_flag_default_off(monkeypatch):
    monkeypatch.delenv("VSOUL_PHASE2_PLANNER_ENABLED", raising=False)
    assert p2.is_phase2_planner_enabled() is False


def test_phase2a_planner_decisions():
    ok = np.full((400, 400, 3), 240, dtype=np.uint8)
    a_ok = p2.assess_source_phase2(ok, {"faces_detected": 1, "is_blurry": False, "tilt_angle_deg": 0.5})
    assert a_ok["yaw_pitch"] == "UNKNOWN"
    assert p2.plan_phase2_processing(a_ok) == ["STANDARD_PROCESSING"]

    dark_tilted = np.full((400, 400, 3), 80, dtype=np.uint8)
    a_dt = p2.assess_source_phase2(dark_tilted, {"faces_detected": 1, "is_blurry": False, "tilt_angle_deg": 5.0})
    d_dt = p2.plan_phase2_processing(a_dt)
    assert "ROLL_CORRECTION_REQUIRED" in d_dt
    assert "GLOBAL_EXPOSURE_CORRECTION_REQUIRED" in d_dt

    small = np.full((150, 150, 3), 120, dtype=np.uint8)
    assert p2.plan_phase2_processing(p2.assess_source_phase2(small)) == ["REJECTED_INPUT"]


def test_phase2a_representative_originals():
    src = pathlib.Path(r"C:\AI\vsoul-studio\outputs\production_acceptance\v13_3_37\batch_sources")
    for name in ["68226.png", "75260.png", "78990.png"]:
        rgb = np.array(Image.open(src / name).convert("RGB"))
        a = p2.assess_source_phase2(rgb, {"faces_detected": 1, "is_blurry": False})
        d = p2.plan_phase2_processing(a)
        assert len(d) >= 1


def test_phase2a_execute_plan_zero_qwen():
    ok = np.full((400, 400, 3), 240, dtype=np.uint8)
    out_ok, info_ok = p2.execute_phase2_plan(ok, ["STANDARD_PROCESSING"])
    assert info_ok["qwen_calls"] == 0 and info_ok["executed"] == []
    assert np.array_equal(out_ok, ok)

    noisy = np.random.default_rng(42).integers(90, 140, (400, 400, 3), dtype=np.uint8)
    out_n, info_n = p2.execute_phase2_plan(noisy, ["MILD_NOISE_CORRECTION_REQUIRED"])
    assert info_n["qwen_calls"] == 0 and "mild_denoise" in info_n["executed"]
    assert out_n.shape == noisy.shape


def test_phase2b_localized_lighting(monkeypatch):
    monkeypatch.delenv("VSOUL_PHASE2B_LIGHTING_ENABLED", raising=False)
    assert p2.is_phase2b_lighting_enabled() is False
    uneven = np.full((200, 200, 3), 140, dtype=np.uint8)
    uneven[:, :100] = 70
    a = p2.assess_source_phase2(uneven)
    assert a["lr_imbalance"] > 0.0
    out, info = p2.correct_localized_lighting(uneven)
    assert info["qwen_calls"] == 0 and info["max_gain_applied"] <= 1.35
    assert out.shape == uneven.shape


def test_phase2b1_intelligent_bypass_on_balanced_lighting():
    img = np.full((240, 240, 3), 140, dtype=np.uint8)
    out, info = p2.correct_localized_lighting(img)
    assert info["bypassed"] is True
    assert info["qwen_calls"] == 0
    assert np.array_equal(out, img)


def test_phase2b1_directional_sunlight_improves_or_rolls_back():
    uneven = np.zeros((240, 240, 3), dtype=np.uint8)
    uneven[:, :120] = 65
    uneven[:, 120:] = 200
    pre = p2.assess_source_phase2(uneven)
    out, info = p2.correct_localized_lighting(uneven)
    post = p2.assess_source_phase2(out)
    assert info["qwen_calls"] == 0
    assert info["bypassed"] is False
    assert post["norm_lr_imbalance"] <= pre["norm_lr_imbalance"]


def test_phase2b2_global_underexposure_routes_to_dprnet():
    dark = np.full((400, 400, 3), 80, dtype=np.uint8)
    a = p2.assess_source_phase2(dark, {"faces_detected": 1, "is_blurry": False, "tilt_angle_deg": 0.0})
    plan = p2.plan_phase2_processing(a)
    assert a["lighting_class"] == "GLOBAL_UNDEREXPOSED"
    assert "GLOBAL_EXPOSURE_CORRECTION_REQUIRED" in plan
    assert "LOCALIZED_LIGHTING_CORRECTION_REQUIRED" not in plan


def test_phase2c6_pose_planner_and_prompt_builder():
    assert p2.plan_pose_phase2({"roll_deg": 0.5, "yaw_deg": 1.0, "pitch_deg": 2.0}) == "NO_POSE_CORRECTION"
    assert p2.plan_pose_phase2({"roll_deg": 4.0, "yaw_deg": 1.0, "pitch_deg": 2.0}) == "DETERMINISTIC_ROLL_CORRECTION"
    assert p2.plan_pose_phase2({"roll_deg": 0.5, "yaw_deg": 12.0, "pitch_deg": 2.0}) == "MODERATE_YAW_CORRECTION_CANDIDATE"
    assert p2.plan_pose_phase2({"roll_deg": 0.5, "yaw_deg": 1.0, "pitch_deg": 12.0}) == "MODERATE_PITCH_CORRECTION_CANDIDATE"
    assert p2.plan_pose_phase2({"roll_deg": 0.5, "yaw_deg": 30.0, "pitch_deg": 2.0}) == "SEVERE_POSE_REJECTED"
    assert p2.plan_pose_phase2({"roll_deg": "UNKNOWN"}) == "MANUAL_REVIEW_REQUIRED"

    assert p2.build_qwen_pose_instruction("NO_POSE_CORRECTION") == ""
    prompt = p2.build_qwen_pose_instruction("MODERATE_PITCH_CORRECTION_CANDIDATE")
    assert "Do not beautify" in prompt and "enlarge eyes" in prompt


def test_shared_phase2_routing_modes():
    ok = np.full((400, 400, 3), 180, dtype=np.uint8)
    a_ok = p2.assess_source_phase2(ok, {"faces_detected": 1, "is_blurry": False, "tilt_angle_deg": 0.0})

    r_quick = p2.route_shared_phase2_operation("quick", a_ok)
    assert r_quick["use_qwen"] is False and r_quick["preserve_clothing"] is True

    r_auto_pose = p2.route_shared_phase2_operation("auto", a_ok, {"roll_deg": 0.5, "yaw_deg": 12.0, "pitch_deg": 1.0})
    assert r_auto_pose["use_qwen"] is True and r_auto_pose["max_qwen_calls"] == 1 and r_auto_pose["preserve_clothing"] is True

    r_swap = p2.route_shared_phase2_operation("uniform_swap", a_ok, {"roll_deg": 0.5, "yaw_deg": 12.0, "pitch_deg": 1.0})
    assert r_swap["use_qwen"] is True and r_swap["max_qwen_calls"] == 1 and r_swap["preserve_clothing"] is False

    fit = p2.build_phase2_uniform_fit_plan(ok, ok)
    assert fit["source"] == "phase2_admitted"
    assert fit["schema_version"] == "phase2_fit_plan_v1"
    assert len(fit["source_sha256"]) == 64 and len(fit["uniform_sha256"]) == 64


def test_uniform_reference_classification_and_extraction():
    garment = np.full((200, 200, 3), 120, dtype=np.uint8)
    out_g, info_g = p2.extract_uniform_garment_only(garment)
    assert info_g["ref_class"] == "GARMENT_ONLY" and info_g["extracted"] is False
    assert np.array_equal(out_g, garment)


def test_phase2d_gaze_flag_and_prompt_builder(monkeypatch):
    monkeypatch.delenv("VSOUL_PHASE2D_GAZE_ENABLED", raising=False)
    assert p2.is_phase2d_gaze_enabled() is False
    assert p2.build_qwen_gaze_instruction("CAMERA_GAZE_CANDIDATE") == ""
    gaze_prompt = p2.build_qwen_gaze_instruction("LEFTWARD_GAZE_CANDIDATE")
    assert "Do not enlarge eyes" in gaze_prompt


def test_phase2e_reconstruction_flag_and_prompt(monkeypatch):
    monkeypatch.delenv("VSOUL_PHASE2E_RECONSTRUCTION_ENABLED", raising=False)
    assert p2.is_phase2e_reconstruction_enabled() is False
    assert p2.build_qwen_reconstruction_instruction("COMPLETE_SOURCE") == ""
    rec_prompt = p2.build_qwen_reconstruction_instruction("MILD_CROWN_CLIPPING")
    assert "Do not invent facial anatomy" in rec_prompt


def test_collar_type_uniform_prompt():
    mandarin = p2.build_qwen_uniform_prompt("MANDARIN")
    assert "Mandarin band collar" in mandarin and "pointed collar tips" in mandarin
    general = p2.build_qwen_uniform_prompt("UNKNOWN")
    assert "Mandarin" not in general


def test_phase7_uniform_analyzer_normalized_schema():
    norm = p2.normalize_uniform_analyzer_schema({"source": "phase2_admitted", "collar_type": "MANDARIN"})
    assert norm["fields"]["collar_type"]["state"] == "VERIFIED_PRESENT"
    assert norm["fields"]["earrings"]["state"] == "UNSUPPORTED"
    assert norm["fields"]["earrings"]["value"] != False  # noqa: E712
    assert norm["disposition"] == "REVIEW_REQUIRED"


def test_phase7c_internal_pilot_gate_isolation(monkeypatch):
    import asyncio
    from types import SimpleNamespace
    import pytest
    from fastapi import HTTPException
    from api import commercial_release as cr

    monkeypatch.delenv("VSOUL_PUBLIC_RELEASE_ENABLED", raising=False)
    monkeypatch.delenv("VSOUL_INTERNAL_PILOT_ENABLED", raising=False)
    loop = asyncio.new_event_loop()
    try:
        with pytest.raises(HTTPException) as exc:
            loop.run_until_complete(cr.require_model_workflow_release())
        assert exc.value.status_code == 403

        # Non-loopback denied
        req_remote = SimpleNamespace(client=SimpleNamespace(host="192.168.1.50"), headers={"X-VSoul-Pilot-Auth": "internal-pilot-authorized"})
        monkeypatch.setenv("VSOUL_INTERNAL_PILOT_ENABLED", "1")
        with pytest.raises(HTTPException):
            loop.run_until_complete(cr.require_internal_pilot_release(req_remote))

        # VSOUL_PUBLIC_RELEASE_ENABLED=1 alone cannot activate internal pilot
        monkeypatch.delenv("VSOUL_INTERNAL_PILOT_ENABLED", raising=False)
        monkeypatch.setenv("VSOUL_PUBLIC_RELEASE_ENABLED", "1")
        req_local = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={"X-VSoul-Pilot-Auth": "internal-pilot-authorized"})
        with pytest.raises(HTTPException):
            loop.run_until_complete(cr.require_internal_pilot_release(req_local))

        # Missing operator header denied
        monkeypatch.setenv("VSOUL_INTERNAL_PILOT_ENABLED", "1")
        req_no_hdr = SimpleNamespace(client=SimpleNamespace(host="127.0.0.1"), headers={})
        with pytest.raises(HTTPException):
            loop.run_until_complete(cr.require_internal_pilot_release(req_no_hdr))

        # Valid loopback + pilot flag + operator header passes
        loop.run_until_complete(cr.require_internal_pilot_release(req_local))
    finally:
        loop.close()


def test_phase2c_pose_flag_default_off(monkeypatch):
    monkeypatch.delenv("VSOUL_PHASE2C_POSE_ENABLED", raising=False)
    assert p2.is_phase2c_pose_enabled() is False


def test_phase2c_pose_classification_and_canvas_roll():
    assert p2.classify_pose_phase2(0.5) == "ROLL_ALIGNED"
    assert p2.classify_pose_phase2(4.0) == "MILD_ROLL"
    assert p2.classify_pose_phase2(-10.0) == "MODERATE_ROLL"
    assert p2.classify_pose_phase2(22.0) == "SEVERE_POSE_DEVIATION"
    assert p2.classify_pose_phase2("UNKNOWN") == "UNKNOWN"

    img = np.full((200, 160, 3), 128, dtype=np.uint8)
    same, info_bypass = p2.correct_roll_deterministic(img, 1.0)
    assert info_bypass["bypassed"] is True
    assert np.array_equal(same, img)

    rot, info_rot = p2.correct_roll_deterministic(img, 6.0)
    assert info_rot["applied"] is True
    assert rot.shape[0] > img.shape[0] and rot.shape[1] > img.shape[1]
