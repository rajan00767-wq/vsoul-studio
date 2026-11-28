import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
from PIL import Image

from pipelines.uniform_swap.semantic_parser import semantic_parser
from pipelines.uniform_swap import garment_registrar
from pipelines.uniform_swap.ontology_registry import (
    CELEBAMASK_HQ_CLASSES,
    LIP20_CLASSES,
    BISENET_HAIR,
    BISENET_ALL_SKIN,
    SCHP_HAIR,
    SCHP_CLOTHING_CLASSES,
)

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"

print(f"Loading {SRC_PATH}...")
src_img = Image.open(SRC_PATH).convert("RGB")
src_rgb = np.array(src_img)
h, w = src_rgb.shape[:2]

parse_res = semantic_parser.parse_source(src_rgb, job_id="audit_v13_3_8")
src_bisenet = parse_res["bisenet_res"]["parsing"]
src_schp = parse_res["schp_labels"]
src_alpha = parse_res["birefnet_alpha"]

print("\n--- BiSeNet Class Histogram ---")
b_vals, b_counts = np.unique(src_bisenet, return_counts=True)
for v, c in zip(b_vals, b_counts):
    cname = CELEBAMASK_HQ_CLASSES.get(v, f"unknown_{v}")
    print(f"  BiSeNet {v:2d} ({cname:15s}): {c:8d} px")

print("\n--- SCHP Class Histogram ---")
s_vals, s_counts = np.unique(src_schp, return_counts=True)
for v, c in zip(s_vals, s_counts):
    cname = LIP20_CLASSES.get(v, f"unknown_{v}")
    print(f"  SCHP {v:2d} ({cname:15s}): {c:8d} px")

# Inspect Scalp (y: 100..450, x: 200..600)
scalp_box = (np.arange(h)[:, None] >= 100) & (np.arange(h)[:, None] <= 450) & (np.arange(w)[None, :] >= 200) & (np.arange(w)[None, :] <= 600)
scalp_hair_bisenet = (src_bisenet == 17) & scalp_box
scalp_hair_schp = (src_schp == 2) & scalp_box
print(f"\nScalp hair px - BiSeNet: {np.sum(scalp_hair_bisenet)}, SCHP: {np.sum(scalp_hair_schp)}, Union: {np.sum(scalp_hair_bisenet | scalp_hair_schp)}")

# Inspect Braid regions
# Upper braid: y in [550, 700], x in [560, 680]
# Middle braid: y in [700, 850], x in [570, 700]
# Bow: y in [740, 910], x in [580, 715]
# Lower braid: y in [850, 1024], x in [590, 720]
regions = {
    "Upper Braid (550..700)": (550, 700, 560, 680),
    "Middle Braid (700..850)": (700, 850, 570, 700),
    "Floral Bow (740..910)": (740, 910, 580, 715),
    "Lower Braid (850..1024)": (850, 1024, 590, 720),
}

print("\n--- Region-by-Region Breakdown ---")
for rname, (y1, y2, x1, x2) in regions.items():
    sub_bisenet = src_bisenet[y1:y2, x1:x2]
    sub_schp = src_schp[y1:y2, x1:x2]
    sub_alpha = src_alpha[y1:y2, x1:x2]
    fg_px = np.sum(sub_alpha > 35)
    print(f"\n{rname} (Total FG px > 35: {fg_px}):")
    
    print("  BiSeNet classes in region:")
    bv, bc = np.unique(sub_bisenet[sub_alpha > 35], return_counts=True)
    for v, c in zip(bv, bc):
        print(f"    Class {v:2d} ({CELEBAMASK_HQ_CLASSES.get(v, 'unk'):12s}): {c:6d} px ({c/max(1, fg_px)*100:4.1f}%)")
        
    print("  SCHP classes in region:")
    sv, sc = np.unique(sub_schp[sub_alpha > 35], return_counts=True)
    for v, c in zip(sv, sc):
        print(f"    Class {v:2d} ({LIP20_CLASSES.get(v, 'unk'):12s}): {c:6d} px ({c/max(1, fg_px)*100:4.1f}%)")

# Check 7,710 skin pixel difference between V13.3.6 and V13.3.7
# In V13.3.6:
# total skin was reported as 218,536 px.
# In V13.3.7:
# total skin was reported as 226,246 px. Difference = +7,710 px.
# Let's inspect how V13.3.6 computed skin vs V13.3.7!
