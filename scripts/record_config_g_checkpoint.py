"""V13.3.13 §2 — freeze Configuration G provenance.

Records commit, branch, working-tree status, effective flags, model versions and
input hashes, so the evidence package can be tied to an exact code state.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "evidence_package"
OUT.mkdir(parents=True, exist_ok=True)

INPUTS = {
    "frozen_source": ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png",
    "normalized_source": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png",
    "uniform_reference": ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png",
    "cached_raw_candidate": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "raw_candidate_resized.png",
}

MODELS = {
    "qwen_image_edit_gguf": ROOT / "models" / "qwen_image_edit",
    "birefnet": ROOT / "models" / "birefnet-hr-matting",
    "lightning_lora": ROOT / "models" / "loras"
    / "Qwen-Image-Edit-2511-Lightning-4steps-V1.0-bf16.safetensors",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args: str) -> str:
    try:
        return subprocess.run(["git", *args], cwd=ROOT, capture_output=True,
                              text=True, check=False).stdout.strip()
    except Exception as e:  # noqa: BLE001
        return f"<error: {e}>"


def main() -> None:
    rec: Dict[str, Any] = {
        "configuration": "G",
        "description": (
            "Config E (semantic-veto corrected) + watershed candidate "
            "partitioning + corrected lattice membership + local ownership "
            "boundary refinement."
        ),
        "production_default": False,
        "git": {
            "branch": git("rev-parse", "--abbrev-ref", "HEAD"),
            "commit": git("rev-parse", "HEAD"),
            "commit_short": git("rev-parse", "--short", "HEAD"),
            "working_tree_clean": git("status", "--porcelain") == "",
            "working_tree_status": git("status", "--porcelain").splitlines()[:40],
            "recent_commits": git("log", "--oneline", "-12").splitlines(),
        },
        "experimental_flags": {
            "UNIFORM_SWAP_EXPERIMENTAL_ACCESSORY_DISCOVERY": "opt-in, default OFF",
            "enable_independent_discovery": True,
            "enable_refined_ownership": True,
            "enable_texture_evidence": True,
            "enable_partitioning": "True for F/G; module default False",
            "ownership_boundary_refinement": "applied in G only; wired into no production path",
        },
        "effective_parameters": {},
        "input_hashes": {},
        "model_versions": {},
    }

    # Effective parameters, read from the modules themselves so the record
    # cannot drift from the code.
    import pipelines.uniform_swap.accessory_discovery as AD
    import pipelines.uniform_swap.candidate_partitioning as CP
    import pipelines.uniform_swap.ownership_boundary_refinement as OBR
    import pipelines.uniform_swap.texture_evidence as TE

    rec["effective_parameters"] = {
        "accessory_discovery": {
            k: getattr(AD, k) for k in (
                "HAIR_CONF_HIGH", "HAIR_CONF_LOW", "GARMENT_CONF_HIGH",
                "ACCEPT_SCORE", "UNCERTAIN_SCORE", "PATTERN_CONTINUITY_FLOOR",
                "W_TOUCHES_HAIR", "W_INSIDE_HAIR_BAND", "W_UNCERTAIN_SEMANTICS",
                "W_RGB_BOUNDARY", "W_COMPACT", "W_OFF_HAIR_EXTENSION",
                "W_GARMENT_CONTINUITY", "W_GARMENT_COLOUR_MATCH",
                "W_DEEP_IN_GARMENT", "W_MEDIAL_TORSO",
                "W_PATTERN_CONTINUITY", "W_LATTICE_MEMBERSHIP",
            )
        },
        "candidate_partitioning": {
            k: getattr(CP, k) for k in (
                "MIN_SPLIT_AREA", "MIN_SUBREGION_AREA",
                "RIDGE_PERCENTILE", "MIN_RIDGE_FRACTION",
            )
        },
        "boundary_refinement": {
            k: getattr(OBR, k) for k in (
                "CONTESTED_BAND_PX", "AMBIGUITY_RATIO", "EDGE_PERCENTILE",
            )
        },
    }

    for name, p in INPUTS.items():
        rec["input_hashes"][name] = (
            {"path": str(p), "exists": True, "sha256": sha256(p),
             "size_bytes": p.stat().st_size}
            if p.exists() else {"path": str(p), "exists": False}
        )

    for name, p in MODELS.items():
        if not p.exists():
            rec["model_versions"][name] = {"path": str(p), "exists": False}
        elif p.is_file():
            rec["model_versions"][name] = {
                "path": str(p), "exists": True, "size_bytes": p.stat().st_size,
                "sha256": sha256(p),
            }
        else:
            files = sorted(x for x in p.iterdir() if x.is_file())
            rec["model_versions"][name] = {
                "path": str(p), "exists": True, "is_directory": True,
                "files": [{"name": f.name, "size_bytes": f.stat().st_size}
                          for f in files[:12]],
            }

    (OUT / "configuration_g_checkpoint.json").write_text(
        json.dumps(rec, indent=2), encoding="utf-8")

    print("=== CONFIGURATION G CHECKPOINT ===")
    print(f"  branch     {rec['git']['branch']}")
    print(f"  commit     {rec['git']['commit']}")
    print(f"  tree clean {rec['git']['working_tree_clean']}")
    print(f"  production default: {rec['production_default']}")
    print("\n  input hashes:")
    for k, v in rec["input_hashes"].items():
        print(f"    {k:<22}{v.get('sha256', 'MISSING')[:32]}")
    print(f"\nWrote {OUT / 'configuration_g_checkpoint.json'}")


if __name__ == "__main__":
    main()
