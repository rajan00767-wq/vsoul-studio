"""Summarize the completed, reference-aligned PA_04 transformation evidence."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def shared_coverage(mask, reference):
    return float((mask & reference).sum() / max(1, reference.sum()))


def compare_presence(root, cases):
    directory = root / "suite_b_end_to_end"
    baseline = np.load(directory / "test_01_baseline" / "reference_presence.npz")
    rows = {}
    for name, case in cases.items():
        with np.load(directory / name / "reference_presence.npz") as data:
            valid = data["valid"].astype(bool) & baseline["valid"].astype(bool)
            reference = data["forward_reference"].astype(bool) & valid
            covering = []
            for index, region in enumerate(case["presence_segmentation"]["regions"]):
                footprint = data[f"region_{index}_footprint"].astype(bool)
                seed = data[f"region_{index}_seed"].astype(bool)
                covering.append((int((footprint & reference).sum()), index, region, footprint, seed))
            _, index, region, footprint, seed = max(covering, key=lambda entry: entry[0])
            summary = dict(region=index, valid_px=int(valid.sum()),
                           footprint_reference_coverage=shared_coverage(footprint, reference),
                           seed_reference_coverage=shared_coverage(seed, reference),
                           decisions=dict(historical=region["historical_decision"], selected=region["decision"]),
                           historical=region["historical"], corrected=region["corrected"])
            summary["parsers_changed_in_reference"] = {
                key: int(((baseline[key] != data[key]) & reference).sum()) for key in ("schp", "bisenet")
            }
            summary["mean_reference_probabilities"] = {
                key: dict(baseline=float(baseline[key][reference].mean()),
                          transformed=float(data[key][reference].mean()),
                          mean_absolute_delta=float(np.abs(data[key][reference] - baseline[key][reference]).mean()))
                for key in ("schp_hair_prob", "schp_clothing_prob") if key in data and key in baseline
            }
            rows[name] = summary
    baseline.close()
    return rows


def main(root):
    report = json.loads((root / "metrics.json").read_text(encoding="utf-8"))
    cases = report["cases"]
    assert set(map(len, cases.values())) == {5}
    baseline = root.parent / "Final_composite.png"
    with Image.open(baseline) as image:
        reference = np.asarray(image)
    with Image.open(root.parent / "frozen_P2_raw_accessory.png") as image:
        frozen_p2 = np.asarray(image) > 0
    for suite, outcomes in cases.items():
        for name, case in outcomes.items():
            directory = root / suite / name
            with Image.open(directory / "valid.png") as image:
                valid = np.asarray(image) > 0
            with Image.open(directory / "composite.png") as image:
                rgb = np.asarray(image)
            with Image.open(directory / "effective_alpha.png") as image:
                alpha = np.asarray(image)
            assert np.all(rgb[~valid] == 211) and not alpha[~valid].any()
            if name == "test_01_baseline":
                assert np.array_equal(reference, rgb)
                with Image.open(directory / "raw_sam.png") as image:
                    assert np.array_equal(frozen_p2, np.asarray(image) > 0)
            case["rgb_sha256"] = digest(directory / "composite.png")
    report["aligned_presence_comparison"] = compare_presence(root, cases["suite_b_end_to_end"])
    report["counts"] = {name: dict(total=len(rows),
                                   original_pass=sum(row["pass"] for row in rows.values()),
                                   corrected_pass=sum(row["corrected_pass"] for row in rows.values()))
                        for name, rows in cases.items()}
    report["preserved_photo_sha256"] = digest(baseline)
    report["preserved_raw_p2_sha256"] = digest(root.parent / "frozen_P2_raw_accessory.png")
    report["generalization"] = json.loads((root / "generalization/metrics.json").read_text(encoding="utf-8"))
    (root / "authoritative_metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    main(parser.parse_args().root)
