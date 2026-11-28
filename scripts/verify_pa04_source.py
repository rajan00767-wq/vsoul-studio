"""V13.3.13 §2 — PA_04 source provenance verification.

Records paths, dimensions and SHA-256 for every PA_04-related image, so the
integration experiment's source can be matched against the previously reviewed
photograph. Exports native-resolution crops of the regions under dispute for
human visual inspection.
"""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "source_verification"
OUT.mkdir(parents=True, exist_ok=True)

CANDIDATES = {
    "frozen_case_source": ROOT / "test_dataset" / "test_images" / "T016-T020" / "no_bows.png",
    "frozen_case_reference": ROOT / "test_dataset" / "uniform_references" / "REF004_vest.png",
    "integration_source_normalized": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "02_normalized_source.png",
    "debug_original_upload": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "01_original_upload.png",
    "debug_original_source": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "01_original_source.png",
    "cached_raw_candidate": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_debug" / "raw_candidate_resized.png",
    "delivered_uniform": ROOT / "outputs" / "production_acceptance"
    / "PA_04_NoBows_Vest_uniform.png",
}


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    report: Dict[str, Any] = {"images": {}}

    for name, p in CANDIDATES.items():
        if not p.exists():
            report["images"][name] = {"path": str(p), "exists": False}
            continue
        im = Image.open(p)
        report["images"][name] = {
            "path": str(p),
            "exists": True,
            "size_bytes": p.stat().st_size,
            "dimensions": list(im.size),
            "mode": im.mode,
            "dpi": list(im.info.get("dpi", ())) or None,
            "sha256": sha256(p),
        }
        # Copy each into the evidence folder at native resolution.
        im.convert("RGB").save(OUT / f"{name}.png")

    # Do the frozen source and the normalized integration source agree?
    a = report["images"].get("frozen_case_source", {})
    b = report["images"].get("integration_source_normalized", {})
    report["provenance_check"] = {
        "frozen_source_sha256": a.get("sha256"),
        "integration_source_sha256": b.get("sha256"),
        "hashes_identical": a.get("sha256") == b.get("sha256"),
        "note": (
            "A hash mismatch is EXPECTED and not a discrepancy: the integration "
            "source is 02_normalized_source.png, the pipeline's aspect-normalised "
            "800x1024 render of the frozen upload. The meaningful question is "
            "whether they depict the same photograph, which requires visual "
            "comparison of the exported images."
        ),
    }

    # Native-resolution crops of the disputed region, on the normalized source.
    src_p = CANDIDATES["integration_source_normalized"]
    if src_p.exists():
        src = np.array(Image.open(src_p).convert("RGB"))
        h, w = src.shape[:2]
        # The legacy "accessory" bbox was x[507..730] y[492..1023].
        crops = {
            "disputed_region_full": (492, min(h, 1024), 460, min(w, 780)),
            "disputed_upper": (480, 760, 460, 780),
            "disputed_lower": (730, min(h, 1024), 500, 760),
            "largest_component": (737, min(h, 737 + 212), 552, min(w, 552 + 139)),
            "head_and_upper_braid": (80, 520, 150, 700),
            "full_frame_thumbnail": (0, h, 0, w),
        }
        for cname, (y1, y2, x1, x2) in crops.items():
            y1, y2 = max(0, y1), min(h, y2)
            x1, x2 = max(0, x1), min(w, x2)
            if y2 > y1 and x2 > x1:
                Image.fromarray(src[y1:y2, x1:x2]).save(OUT / f"crop_{cname}.png")
        report["crops_exported"] = {k: list(v) for k, v in crops.items()}

    (OUT / "source_verification.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== PA_04 SOURCE PROVENANCE ===\n")
    for name, info in report["images"].items():
        if not info.get("exists"):
            print(f"  MISSING  {name}: {info['path']}")
            continue
        print(f"  {name}")
        print(f"     path   {info['path']}")
        print(f"     dims   {info['dimensions']}  mode={info['mode']}  dpi={info['dpi']}")
        print(f"     sha256 {info['sha256']}")
    pc = report["provenance_check"]
    print(f"\n  frozen vs integration hashes identical: {pc['hashes_identical']}")
    print(f"\nWrote {OUT / 'source_verification.json'}")
    print(f"Evidence images and crops in {OUT}")


if __name__ == "__main__":
    main()
