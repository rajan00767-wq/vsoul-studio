"""V13.3.13 §3 — rigorous set accounting for the legacy vs Config E masks.

Answers the directive's challenge: the report said "13,512 removed ROI pixels"
while the net ROI reduction is 13,594 - 316 = 13,278. Those are different
quantities and both can be true; this proves which is which with set identities
that must hold exactly.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

AUDIT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "removal_audit"
OUT = ROOT / "outputs" / "production_acceptance" / "pa04_v13_3_13" / "pixel_accounting"
OUT.mkdir(parents=True, exist_ok=True)

BOW_ROI = (700, 980, 520, 720)


def load(name: str) -> np.ndarray:
    return np.array(Image.open(AUDIT / f"{name}.png").convert("L")) > 127


def account(L: np.ndarray, E: np.ndarray, label: str) -> Dict[str, Any]:
    inter = L & E
    l_only = L & ~E
    e_only = E & ~L
    sym = l_only | e_only
    d: Dict[str, Any] = {
        "legacy_area": int(L.sum()),
        "experimental_area": int(E.sum()),
        "intersection_area": int(inter.sum()),
        "legacy_only_area": int(l_only.sum()),
        "experimental_only_area": int(e_only.sum()),
        "symmetric_difference": int(sym.sum()),
        "net_area_difference": int(L.sum()) - int(E.sum()),
    }
    # Identities that must hold exactly.
    d["identity_legacy_ok"] = (d["intersection_area"] + d["legacy_only_area"]
                               == d["legacy_area"])
    d["identity_experimental_ok"] = (d["intersection_area"] + d["experimental_only_area"]
                                     == d["experimental_area"])
    d["identity_net_ok"] = (d["legacy_only_area"] - d["experimental_only_area"]
                            == d["net_area_difference"])
    d["scope"] = label
    return d


def main() -> None:
    L = load("01_legacy_accessory")
    E = load("03_expE_final_accessory")
    h, w = L.shape
    roi = np.zeros((h, w), dtype=bool)
    roi[BOW_ROI[0]:BOW_ROI[1], BOW_ROI[2]:BOW_ROI[3]] = True

    full = account(L, E, "whole_frame")
    bow = account(L & roi, E & roi, "bow_roi")

    report: Dict[str, Any] = {
        "whole_frame": full,
        "bow_roi": bow,
        "bow_roi_box": list(BOW_ROI),
        "discrepancy_explanation": {
            "reported_removed_roi_px": bow["legacy_only_area"],
            "net_roi_reduction_px": bow["net_area_difference"],
            "difference": bow["legacy_only_area"] - bow["net_area_difference"],
            "resolution": (
                "Both figures are correct and measure different things. "
                "'Removed' is the legacy-only set: pixels the legacy mask held "
                "that Config E does not. 'Net reduction' is legacy_area minus "
                "experimental_area, which nets off the experimental-only pixels "
                "Config E ADDED in the same region. The identity "
                "legacy_only - experimental_only = net_difference holds exactly, "
                "so the gap equals the experimental-only area."
            ),
        },
    }

    for name, m in (("legacy", L), ("experimental", E), ("intersection", L & E),
                    ("legacy_only_removed", L & ~E), ("experimental_only_added", E & ~L),
                    ("symmetric_difference", (L & ~E) | (E & ~L))):
        Image.fromarray((m.astype(np.uint8) * 255)).save(OUT / f"mask_{name}.png")
        Image.fromarray(((m & roi).astype(np.uint8) * 255)).save(OUT / f"roi_{name}.png")

    (OUT / "pixel_accounting.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== V13.3.13 §3 PIXEL ACCOUNTING ===")
    for scope, d in (("WHOLE FRAME", full), ("BOW ROI", bow)):
        print(f"\n{scope}")
        for k in ("legacy_area", "experimental_area", "intersection_area",
                  "legacy_only_area", "experimental_only_area",
                  "symmetric_difference", "net_area_difference"):
            print(f"  {k:<26}{d[k]:>8}")
        print(f"  identity legacy  = inter + legacy_only : {d['identity_legacy_ok']}")
        print(f"  identity exp     = inter + exp_only    : {d['identity_experimental_ok']}")
        print(f"  identity net     = l_only - e_only     : {d['identity_net_ok']}")

    ex = report["discrepancy_explanation"]
    print(f"\n=== DISCREPANCY ===")
    print(f"  removed (legacy-only) in ROI : {ex['reported_removed_roi_px']}")
    print(f"  net ROI reduction            : {ex['net_roi_reduction_px']}")
    print(f"  difference (= exp-only added): {ex['difference']}")
    print(f"\nWrote {OUT / 'pixel_accounting.json'}")


if __name__ == "__main__":
    main()
