import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from api.school_id_phase1 import GARMENT_CHECKS, accessory_decision, route_decision
from v13_3_28_qwen import professional_uniform_prompt


@pytest.fixture
def accessories():
    return {"hair": "pass", "facial": "pass", "ear": "pass", "neck": "removed",
            "school_uniform": "pass"}


def test_necklace_removed_only_when_policy_permits(accessories):
    assert accessory_decision(accessories) == "ACCESSORY_CHECK_PASSED"
    assert accessory_decision(accessories, "PRESERVE") == "ACCESSORY_REVIEW_REQUIRED"
    accessories["neck"] = "retained"
    assert accessory_decision(accessories) == "ACCESSORY_REVIEW_REQUIRED"
    assert accessory_decision(accessories, "PRESERVE") == "ACCESSORY_CHECK_PASSED"


@pytest.mark.parametrize("category", ["hair", "facial", "ear", "school_uniform"])
def test_required_accessory_categories_remain_independent(accessories, category):
    assert accessory_decision({**accessories, category: "fail"}) == "ACCESSORY_REVIEW_REQUIRED"


def test_neck_damage_and_legacy_failure_still_block(accessories):
    findings = dict.fromkeys(GARMENT_CHECKS, "pass")
    findings.update(identity="pass", neck="fail", shoulders="pass", hair_accessories="fail")
    options = {"source": "ELIGIBLE", "observed_face": True, "findings": findings}
    assert route_decision("qwen_direct", **options, accessories=accessories) == "COLLAR_BOUNDARY_FAILED"
    findings["neck"] = "pass"
    assert route_decision("qwen_direct", **options) == "ACCESSORY_REVIEW_REQUIRED"
    assert route_decision("qwen_direct", **options, accessories=accessories) == "FINAL_REVIEW_REQUIRED"


@pytest.mark.parametrize(("tie", "instruction"), [("absent", "Use no tie."),
                                                   ("reference", "Keep the exact reference tie.")])
def test_dynamic_policy_preserves_configured_tie(tie, instruction):
    profile = {"badge": "absent", "tie": tie, "neck_accessories": "REMOVE"}
    prompt = professional_uniform_prompt(profile)
    assert instruction in prompt
    assert "Remove personal neck accessories, including necklaces, chains, beads and pendants" in prompt
    assert "Preserve natural neck skin and anatomy." in prompt
    assert "braids, ribbons, ties in hair, glasses, bindi, earrings, hair clips" in prompt
