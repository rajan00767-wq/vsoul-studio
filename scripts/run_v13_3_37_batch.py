"""Execute a reviewed V13.3.37 source with the existing locked Qwen configuration."""
import json
import sys
from pathlib import Path
from time import perf_counter

from v13_3_25_batch import face_provider
from school_id_adaptive_framing import SchoolFrame, preflight
from v13_3_28_qwen import professional_uniform_prompt, run
from v13_3_28_scope import VERSION, DEST, enter

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
REFERENCE = "e391b663d22db6d0722b864eccda48e89f25349b7ceef4e9f03eae8b54d912f0"


def launch(case):
    from api.school_id_phase1 import DEFAULT_NECK_ACCESSORY_POLICY

    if VERSION != "37":
        raise ValueError("Use the V13.3.37 offline runtime")
    manifest_path = DEST / "phase1_comparison_intake.json"
    manifest = json.loads(manifest_path.read_bytes())
    authorization = json.loads((DEST / "authorization_inventory.json").read_bytes())
    if (authorization.get("reference_extension_confirmed") is not True
            or manifest["uniform_reference"]["sha256"] != REFERENCE):
        raise ValueError("Missing exact batch reference approval")
    prior = json.loads((DEST.parent / "v13_3_36/qwen_badge_free_boy_a_claim.json").read_bytes())
    profile = dict(manifest["school_profile"])
    neck_policy = profile.pop("neck_accessories", DEFAULT_NECK_ACCESSORY_POLICY)
    if professional_uniform_prompt(profile) != prior["prompt"]:
        raise ValueError("Prompt differs from the locked run")
    professional_uniform_prompt({**profile, "neck_accessories": neck_policy})
    selected = manifest["cases"][case]
    submitted = json.loads((DEST / "submitted_hash_geometry.json").read_bytes())
    audit = submitted[selected["original_filename"]]
    if audit.get("disposition") != "eligible" or audit["sha256"] != selected["source_sha256"]:
        raise ValueError("Source has no matching eligible intake record")
    enter()
    started = perf_counter()
    outcome = preflight(DEST.parent / selected["source"], manifest_path, face_provider(), SchoolFrame())
    outcome["cpu_intake_seconds"] = perf_counter() - started
    (DEST / f"{case}_cpu_intake.json").write_text(json.dumps(outcome, indent=2), encoding="utf-8")
    if outcome["status"] != "GEOMETRY_PASS":
        raise ValueError(outcome["status"])
    run(experiment="badge_free_resolution", case=case, resolution="a", neck_accessory_policy=neck_policy)


if __name__ == "__main__":
    launch(sys.argv[1])
