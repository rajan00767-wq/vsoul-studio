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
    assert "LIGHTING_CORRECTION_REQUIRED" in d_dt

    small = np.full((150, 150, 3), 120, dtype=np.uint8)
    assert p2.plan_phase2_processing(p2.assess_source_phase2(small)) == ["REJECTED_INPUT"]


def test_phase2a_representative_originals():
    src = pathlib.Path(r"C:\AI\vsoul-studio\outputs\production_acceptance\v13_3_37\batch_sources")
    for name in ["68226.png", "75260.png", "78990.png"]:
        rgb = np.array(Image.open(src / name).convert("RGB"))
        a = p2.assess_source_phase2(rgb, {"faces_detected": 1, "is_blurry": False})
        d = p2.plan_phase2_processing(a)
        assert len(d) >= 1
