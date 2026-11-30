from pathlib import Path
import sys

from api.school_id_phase1 import badge_free_review

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from v13_3_28_qwen import professional_uniform_prompt


def test_badge_free_prompt_overrides_reference_markings_and_preserves_tie():
    prompt = professional_uniform_prompt({"badge": "absent", "tie": "reference"})
    assert "school badges, logos, emblems and lettering" in prompt
    assert "shown in either image" in prompt
    assert "cloth and pattern naturally" in prompt
    assert "without patches or texture distortion" in prompt
    assert "Keep the exact reference tie." in prompt
    assert "Keep the exact reference badge" not in prompt


def test_badge_free_review_requires_visible_evidence_and_continuous_fabric():
    assert badge_free_review({}) == "FINAL_REVIEW_REQUIRED"
    assert badge_free_review({"visible_garment_markings": "present"}) == "GARMENT_FIT_FAILED"
    assert badge_free_review({"visible_garment_markings": "absent", "badge_area_texture": "distorted"}) == "GARMENT_FIT_FAILED"
    assert badge_free_review({"visible_garment_markings": "absent", "badge_area_texture": "continuous"}) == "BADGE_FREE_CHECK_PASSED"


def test_badge_inclusion_remains_configurable_independently_of_tie():
    prompt = professional_uniform_prompt({"badge": "reference", "tie": "absent"})
    assert "Keep the exact reference badge and placement." in prompt
    assert "Use no tie." in prompt
    assert "Remove all school badges" not in prompt
