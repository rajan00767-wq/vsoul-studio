from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from v13_3_28_qwen import professional_uniform_prompt, unified_professional_prompt


def test_unified_prompt_controls_lighting_without_removing_profile_constraints():
    profile = {"tie": "reference", "badge": "absent", "neck_accessories": "REMOVE"}
    prompt = unified_professional_prompt(profile)
    for clause in ("Keep the exact reference tie.", "Use no badge.", "Remove personal neck accessories",
                   "white neckline inserts", "soft, natural light", "Preserve eye shape",
                   "facial hair", "Do not unnecessarily change the background."):
        assert clause in prompt
    assert "orientation, framing, lighting and background" not in prompt
    assert "soft, natural light" not in professional_uniform_prompt(profile)


def test_unified_prompt_uses_school_tie_and_neck_config():
    prompt = unified_professional_prompt({"tie": "absent", "badge": "reference", "neck_accessories": "PRESERVE"})
    assert "Use no tie." in prompt
    assert "Keep the exact reference badge and placement." in prompt
    assert "and personal neck jewelry." in prompt
    assert "Remove personal neck accessories" not in prompt
