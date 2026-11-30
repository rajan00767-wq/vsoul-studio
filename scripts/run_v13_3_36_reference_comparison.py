"""Run one controlled reference comparison from an operator-approved file."""
import argparse
import json

from PIL import Image

from prepare_v13_3_36_reference import DEST, EVIDENCE, EXPECTED, SOURCE, digest
from v13_3_28_qwen import LORA, professional_uniform_prompt, run
from v13_3_28_scope import VERSION, enter

CASES = ("earrings", "braids", "boy")
BASELINE = EVIDENCE / "v13_3_35"


def approved_reference(approval_path):
    if not approval_path.is_file():
        raise ValueError("Operator approval is required before generation")
    approval = json.loads(approval_path.read_bytes())
    candidate = DEST / "uniform_badge_free_PROPOSED.png"
    if (approval.get("decision") != "approved" or not approval.get("operator_confirmation")
            or approval.get("candidate_sha256") != digest(candidate)
            or approval.get("candidate_sha256") == EXPECTED
            or approval.get("original_sha256") != EXPECTED or digest(SOURCE) != EXPECTED):
        raise ValueError("Operator approval does not match the exact reference files")
    with Image.open(candidate) as image:
        if image.size != (800, 1024) or image.mode != "RGB":
            raise ValueError("The comparison requires the approved reference geometry and RGB mode")
    return candidate, approval["candidate_sha256"]


def launch(case):
    if VERSION != "36":
        raise ValueError("Use the dedicated V13.3.36 runtime")
    reference, sha256 = approved_reference(DEST / "reference_operator_approval.json")
    manifest = json.loads((BASELINE / "phase1_comparison_intake.json").read_bytes())
    if manifest["uniform_reference"]["sha256"] != EXPECTED:
        raise ValueError("Baseline geometry or garment provenance changed")
    for earlier in CASES[:CASES.index(case)]:
        events = DEST / f"wfp_{earlier}_events.json"
        result = DEST / f"qwen_badge_free_{earlier}_a_result.json"
        if not events.is_file() or not result.is_file():
            raise ValueError(f"Collect the previous {earlier} worker's WFP evidence first")
        pid = json.loads(result.read_bytes())["pid"]
        if not any(event["event_id"] == 5157 and event["process_id"] == pid
                   and event["destination"] == "1.1.1.1" and str(event["port"]) == "443"
                   for event in json.loads(events.read_bytes())):
            raise ValueError(f"The previous {earlier} worker's WFP evidence does not match")
    claim = json.loads((BASELINE / f"qwen_badge_free_{case}_a_claim.json").read_bytes())
    if (claim["prompt"] != professional_uniform_prompt(manifest["school_profile"]) or claim["seed"] != 42
            or claim["steps"] != 4 or claim["true_cfg_scale"] != 1.0 or claim["adapter"] != LORA.name):
        raise ValueError("The baseline configuration is no longer reproducible")
    manifest["uniform_reference"] = {"path": reference.relative_to(EVIDENCE).as_posix(), "sha256": sha256}
    (DEST / "phase1_comparison_intake.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    enter()
    run(experiment="badge_free_resolution", case=case, resolution="a")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=CASES)
    launch(parser.parse_args().case)
