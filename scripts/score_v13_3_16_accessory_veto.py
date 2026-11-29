"""Score the source garment-fragment veto on the approved pilot source caches."""

import argparse
import json
from pathlib import Path

import numpy as np

from pipelines.uniform_swap.source_first_transfer import separated_garment_fragments


def evaluate(pilot):
    results = {}
    for reference_file in sorted((pilot / "correction_review").glob("pilot-*.npz")):
        case = reference_file.stem
        cache = pilot / "execution" / case / "baseline" / "source_cache.npz"
        with np.load(cache) as source, np.load(reference_file) as reference:
            face_rows = np.where(source["face"])[0]
            scale = float(face_rows.max() - face_rows.min() + 1)
            candidate = source["accessory"].astype(bool)
            fragments = separated_garment_fragments(
                candidate, source["hair"].astype(bool), source["schp"], source["bisenet"], scale
            )
            scored = reference["scored"] & ~reference["excluded"]
            instances = {
                label: {"reference_px": int((scored & reference[label]).sum()),
                        "upstream_candidate_px": int((candidate & scored & reference[label]).sum()),
                        "vetoed_reference_px": int((fragments & scored & reference[label]).sum())}
                for label in reference.files if label.startswith(("bow-", "tie-"))
            }
            results[case] = {
                "source_candidate_px": int(candidate.sum()), "excluded_px": int(fragments.sum()),
                "scored_candidate_px": int((candidate & scored).sum()), "scored_garment_veto_px":
                int((fragments & scored & reference["garment"]).sum()),
                "scored_veto_px": int((fragments & scored).sum()), "instances": instances,
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pilot", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    args.output.write_text(json.dumps(evaluate(args.pilot), indent=2), encoding="utf-8")
