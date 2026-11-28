import sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image
from pipelines.uniform_swap.semantic_parser import semantic_parser

DEBUG_DIR = ROOT / "outputs" / "production_acceptance" / "PA_04_NoBows_Vest_debug"
SRC_PATH = DEBUG_DIR / "02_normalized_source.png"
src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
h, w = src_rgb.shape[:2]

parse_res = semantic_parser.parse_source(src_rgb, job_id="audit_v13_3_8")
src_bisenet = parse_res["bisenet_res"]["parsing"]
src_schp = parse_res["schp_labels"]
src_alpha = parse_res["birefnet_alpha"]

from scripts.run_v13_3_8_pa04_ablation import build_independent_ground_truth_reference_pa04

gt_refs = build_independent_ground_truth_reference_pa04(h, w, src_rgb)
print("GT Scalp Hair px:", np.sum(gt_refs["gt_scalp_hair"]))
print("GT Braid Hair px:", np.sum(gt_refs["gt_braid_hair"]))
print("GT Floral Bow px:", np.sum(gt_refs["gt_floral_bow"]))
print("GT Dress Exclusion px:", np.sum(gt_refs["gt_dress_exclusion"]))

# Inspect hair candidates
raw_hair = ((src_bisenet == 17) | (src_schp == 2)) & (src_alpha > 20)
print("\nRaw hair px:", np.sum(raw_hair))
print("Raw hair in GT Scalp:", np.sum(raw_hair & gt_refs["gt_scalp_hair"]))
print("Raw hair in GT Braid:", np.sum(raw_hair & gt_refs["gt_braid_hair"]))
print("Raw hair in GT Bow:", np.sum(raw_hair & gt_refs["gt_floral_bow"]))
print("Raw hair in GT Dress Exclusion:", np.sum(raw_hair & gt_refs["gt_dress_exclusion"]))

# Where does raw hair intersect gt_dress_exclusion?
dress_hair_intersect = raw_hair & gt_refs["gt_dress_exclusion"]
if np.sum(dress_hair_intersect) > 0:
    ys, xs = np.where(dress_hair_intersect)
    print(f"Intersect with dress: y in [{ys.min()}, {ys.max()}], x in [{xs.min()}, {xs.max()}]")
    print("Classes in intersection:")
    bv, bc = np.unique(src_bisenet[dress_hair_intersect], return_counts=True)
    print("  BiSeNet:", dict(zip(bv.tolist(), bc.tolist())))
    sv, sc = np.unique(src_schp[dress_hair_intersect], return_counts=True)
    print("  SCHP:", dict(zip(sv.tolist(), sc.tolist())))
