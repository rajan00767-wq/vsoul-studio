import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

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
src_person_matte = (src_alpha.astype(np.float32) / 255.0).clip(0.0, 1.0)

# In V13.3.6:
# protected_face_core = np.isin(src_bisenet, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)) & (src_person_matte > 0.20)
# authentic_neck = (src_bisenet == 14) & (src_person_matte > 0.20)
# authentic_skin_mask_v13_3_6 = protected_face_core | (authentic_neck & (np.arange(h)[:, None] > src_chin_y - 10))
# Let's check:
chin_y = 628
v6_face = np.isin(src_bisenet, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13)) & (src_person_matte > 0.20)
v6_neck = (src_bisenet == 14) & (src_person_matte > 0.20) & (np.arange(h)[:, None] > chin_y - 10)
v6_total_skin = v6_face | v6_neck
print(f"V13.3.6 calculated skin: {np.sum(v6_total_skin)} px")

# In V13.3.7:
# is_skin_bisenet = np.isin(src_bisenet, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
# is_skin_schp = (src_schp == 13)
# all_source_skin = (is_skin_bisenet | is_skin_schp) & ~src_clothing & (src_alpha > 35)
# num_sk, sk_labels, sk_stats, _ = cv2.connectedComponentsWithStats(all_source_skin.astype(np.uint8))
# main_idx = max(range(1, num_sk), key=lambda idx: sk_stats[idx, cv2.CC_STAT_AREA])
# authentic_head_neck_mask = (sk_labels == main_idx)
is_skin_bisenet = np.isin(src_bisenet, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
is_skin_schp = (src_schp == 13)
is_cloth_bisenet = (src_bisenet == 16) & (np.arange(h)[:, None] > chin_y) & ~np.isin(src_schp, (2, 3, 13))
src_clothing = (np.isin(src_schp, (5, 6, 7, 8, 9, 10, 11, 16)) | is_cloth_bisenet) & ~np.isin(src_schp, (2, 3, 13))

v7_all_skin = (is_skin_bisenet | is_skin_schp) & ~src_clothing & (src_alpha > 35)
import cv2
num_sk, sk_labels, sk_stats, _ = cv2.connectedComponentsWithStats(v7_all_skin.astype(np.uint8))
main_idx = max(range(1, num_sk), key=lambda idx: sk_stats[idx, cv2.CC_STAT_AREA])
v7_total_skin = (sk_labels == main_idx)
print(f"V13.3.7 calculated skin: {np.sum(v7_total_skin)} px")

diff_px = np.sum(v7_total_skin) - np.sum(v6_total_skin)
print(f"Difference: {diff_px} px")

# Where are these extra pixels?
extra_in_v7 = v7_total_skin & ~v6_total_skin
print(f"Extra in V7: {np.sum(extra_in_v7)} px")
extra_schp = extra_in_v7 & is_skin_schp & ~is_skin_bisenet
print(f"  From SCHP class 13 (Face/Neck) where BiSeNet was not skin: {np.sum(extra_schp)} px")
extra_matte = extra_in_v7 & (src_person_matte <= 0.20) & (src_alpha > 35)
print(f"  From alpha threshold difference (matte > 0.20 vs alpha > 35, where 35/255 = 0.137): {np.sum(extra_matte)} px")
extra_neck_y = extra_in_v7 & (src_bisenet == 14) & (np.arange(h)[:, None] <= chin_y - 10)
print(f"  From neck skin above chin_y - 10 (submandibular): {np.sum(extra_neck_y)} px")
