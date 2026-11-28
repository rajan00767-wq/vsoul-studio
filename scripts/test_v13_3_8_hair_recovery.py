import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import cv2
import numpy as np
from PIL import Image
from pipelines.uniform_swap.semantic_parser import semantic_parser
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
src_rgb = np.array(Image.open(SRC_PATH).convert("RGB"))
h, w = src_rgb.shape[:2]

parse_res = semantic_parser.parse_source(src_rgb, job_id="audit_v13_3_8")
src_bisenet = parse_res["bisenet_res"]["parsing"]
src_schp = parse_res["schp_labels"]
src_alpha = parse_res["birefnet_alpha"]

chin_y = 628
fcx = 400
fw = 300
fh = 487

# 1. Authentic head-neck mask (verified from V13.3.7)
is_skin_bisenet = np.isin(src_bisenet, (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14))
is_skin_schp = (src_schp == 13)
is_cloth_bisenet = (src_bisenet == 16) & (np.arange(h)[:, None] > chin_y) & ~np.isin(src_schp, (2, 3, 13))
src_clothing_torso = (np.isin(src_schp, (5, 6, 7, 8, 9, 10, 11, 16)) | is_cloth_bisenet) & ~np.isin(src_schp, (2, 3, 13))

all_source_skin = (is_skin_bisenet | is_skin_schp) & ~src_clothing_torso & (src_alpha > 35)
num_sk, sk_labels, sk_stats, _ = cv2.connectedComponentsWithStats(all_source_skin.astype(np.uint8))
main_idx = max(range(1, num_sk), key=lambda idx: sk_stats[idx, cv2.CC_STAT_AREA])
authentic_head_neck_mask = (sk_labels == main_idx)

# 2. Complete Hair Recovery
# Hair candidates: BiSeNet == 17 | SCHP == 2
# DO NOT SUBTRACT src_clothing! Hair lies in front of clothing!
hair_candidates = ((src_bisenet == 17) | (src_schp == 2)) & ~authentic_head_neck_mask & (src_alpha > 20)

# Scalp hair (upper head)
scalp_hair = hair_candidates & (np.arange(h)[:, None] <= chin_y + int(0.10 * fh))
# Braid hair (lower hair)
braid_hair = hair_candidates & (np.arange(h)[:, None] > chin_y + int(0.10 * fh))

# Keep braid connected components
num_b, b_labels, b_stats, _ = cv2.connectedComponentsWithStats(braid_hair.astype(np.uint8))
clean_braid_hair = np.zeros((h, w), dtype=bool)
for idx in range(1, num_b):
    area = b_stats[idx, cv2.CC_STAT_AREA]
    if area >= 50:
        clean_braid_hair |= (b_labels == idx)

full_hair_mask = scalp_hair | clean_braid_hair

# 3. Genuine Floral Bow Recovery
# The floral bow is attached to the braid in the braid corridor
# Braid corridor: within 22 px of braid hair, on the lateral side (x >= 560), y in [720, 930]
braid_dil_22 = cv2.dilate(clean_braid_hair.astype(np.uint8), np.ones((22, 22), np.uint8)).astype(bool)
hsv = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2HSV)
sat = hsv[:, :, 1]
val = hsv[:, :, 2]
hue = hsv[:, :, 0]

# Bow petals and ribbon:
# Pink/mauve/peach floral fabric (sat >= 22, val in [35, 240])
# Bounded to lateral braid anchor (not central chest)
bow_corridor = (
    braid_dil_22
    & (np.arange(h)[:, None] >= 720)
    & (np.arange(h)[:, None] <= 930)
    & (np.arange(w)[None, :] >= 565)
    & (np.arange(w)[None, :] <= 720)
    & ~authentic_head_neck_mask
    & ~full_hair_mask
    & (src_alpha > 35)
)

bow_cand = bow_corridor & (sat >= 22) & (val >= 35) & (val <= 245)
# Exclude central dress (x < 565) and lower vest/dress (y > 930)
num_bow, bow_labels, bow_stats, _ = cv2.connectedComponentsWithStats(bow_cand.astype(np.uint8))
genuine_bow_mask = np.zeros((h, w), dtype=bool)
for idx in range(1, num_bow):
    area = bow_stats[idx, cv2.CC_STAT_AREA]
    if area >= 15:
        genuine_bow_mask |= (bow_labels == idx)

# Morphological close to bridge delicate petal boundaries
k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
genuine_bow_mask = cv2.morphologyEx(genuine_bow_mask.astype(np.uint8), cv2.MORPH_CLOSE, k_close).astype(bool)
genuine_bow_mask &= ~authentic_head_neck_mask
genuine_bow_mask &= ~full_hair_mask

# Joint Hair + Accessory Asset
joint_hair_acc = full_hair_mask | genuine_bow_mask

print(f"Scalp hair px: {np.sum(scalp_hair)}")
print(f"Braid hair px: {np.sum(clean_braid_hair)}")
print(f"Genuine bow px: {np.sum(genuine_bow_mask)}")
print(f"Joint hair-accessory px: {np.sum(joint_hair_acc)}")

# Check connectivity of braid in joint asset
num_j, j_labels, j_stats, _ = cv2.connectedComponentsWithStats((clean_braid_hair | genuine_bow_mask).astype(np.uint8))
print(f"Connected components in braid+bow structure: {num_j - 1}")
for i in range(1, num_j):
    print(f"  Component {i}: area={j_stats[i, cv2.CC_STAT_AREA]}, y=[{j_stats[i, cv2.CC_STAT_TOP]}, {j_stats[i, cv2.CC_STAT_TOP] + j_stats[i, cv2.CC_STAT_HEIGHT]}]")
